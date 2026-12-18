import argparse
import os
import pickle
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from scipy.optimize import minimize

from common import OUT_DIR, load_all, split_train, write_submission

ap = argparse.ArgumentParser()
ap.add_argument("--dump", default="dump_skL.pkl")
ap.add_argument("--rank_run", default="stack_full5")
ap.add_argument("--unseen_ce", default="cel")
ap.add_argument("--beta", type=float, default=0.5)
ap.add_argument("--N", type=int, default=20)
ap.add_argument("--l2", type=float, default=1.0)
ap.add_argument("--seen_mix", type=float, default=0.5, help="ac2: weight of the per-query seen curve vs global rs")
ap.add_argument("--out", default="ac")
args = ap.parse_args()
SCR = OUT_DIR / "seen_rank"
SCR = Path(os.environ.get("SCR_DIR", SCR))
N = args.N

catalog, train, test = load_all()
cat_ids = np.array([it["item_id"] for it in catalog]); id2idx = {c: i for i, c in enumerate(cat_ids)}
tr, va = split_train(train)
sv = np.zeros(len(cat_ids), bool); sv[[id2idx[q["item_id"]] for q in tr]] = True
gold = {q["query_id"]: id2idx[q["item_id"]] for q in train}
del train, test, tr, va


def zs(s):
    s = np.asarray(s, float); return (s - s.mean()) / (s.std() + 1e-9)


def pad(k):
    return np.r_[k, np.full(N - len(k), k.min() - 30.0)] if len(k) < N else k[:N]


rv = pickle.load(open(OUT_DIR / f"{args.rank_run}_val_full.pkl", "rb"))
_v = pickle.load(open(OUT_DIR / f"{args.unseen_ce}_val_unseen_ce.pkl", "rb"))
vm = {q: (c[c >= 0], b[c >= 0], e[c >= 0]) for q, c, b, e in zip(_v["query_ids"], _v["cand"], _v["base"], _v["ce"])}
KU, Y = [], []
for q, c in zip(rv["query_ids"], rv["cand"]):
    vl = [int(x) for x in c if not sv[x]]
    uc, ub, ue = vm[q]
    _us = set(int(x) for x in uc); assert len(_us) == len(uc)
    ku = zs(ub) + args.beta * zs(ue); o = np.argsort(-ku, kind="stable")
    lst = [int(uc[j]) for j in o] + [x for x in vl if x not in _us]
    KU.append(pad(ku[o])); g = gold[q]
    Y.append(min(lst.index(g), N) if g in lst[:len(uc)] else N)
KU = np.array(KU); Y = np.array(Y)
print(f"val: {len(Y)} queries, gold in CE top-{N}: {np.mean(Y < N):.4f}, R@1 {np.mean(Y < 1):.4f} R@10 {np.mean(Y < 10):.4f}")


def feats(ku):
    d = ku - ku[:, :1]
    p = np.exp(4.0 * d); p /= p.sum(1, keepdims=True)
    ent = -(p * np.log(p + 1e-12)).sum(1)
    g1, g9 = ku[:, 0] - ku[:, 1], np.minimum(ku[:, 0] - ku[:, 9], 30.0)
    return np.c_[np.ones(len(ku)), ku[:, 0], g1, ku[:, 0] - ku[:, 4], g9, ent, ent ** 2, ku[:, 0] ** 2, g1 ** 2], np.maximum(d, -30.0)


def unpack(th, nh):
    return th[0], th[1:N + 1], th[N + 1:N + 1 + nh]


def logp(th, H, D):
    T, w, a = unpack(th, H.shape[1])
    L = np.c_[T * D + w[None, :], H @ a]
    L = L - L.max(1, keepdims=True)
    return L - np.log(np.exp(L).sum(1, keepdims=True))


def nll(th, H, D, y):
    lp = logp(th, H, D)
    _, w, a = unpack(th, H.shape[1])
    return -lp[np.arange(len(y)), y].mean() + args.l2 * 1e-3 * (np.sum(np.diff(w) ** 2) + np.sum(a[1:] ** 2))


def fit(H, D, y):
    th0 = np.zeros(1 + N + H.shape[1]); th0[0] = 1.0
    th0[N + 1] = np.log(np.mean(y == N) / max(1e-3, np.mean(y == 0)))
    return minimize(nll, th0, args=(H, D, y), method="L-BFGS-B").x


H, D = feats(KU)
prior = np.bincount(Y, minlength=N + 1) / len(Y)
fold = np.arange(len(Y)) % 5; np.random.default_rng(0).shuffle(fold)
P_oof = np.zeros((len(Y), N + 1)); ll_m, ll_p = [], []
for f in range(5):
    trn, tst = fold != f, fold == f
    th = fit(H[trn], D[trn], Y[trn])
    P_oof[tst] = np.exp(logp(th, H[tst], D[tst]))
    pr = (np.bincount(Y[trn], minlength=N + 1) + 0.5) / (trn.sum() + 0.5 * (N + 1))
    ll_m.append(-np.log(P_oof[tst][np.arange(tst.sum()), Y[tst]]).mean()); ll_p.append(-np.log(pr[Y[tst]]).mean())
print(f"5-fold CV log-loss: model {np.mean(ll_m):.4f} vs global rank prior {np.mean(ll_p):.4f} (per fold model {np.round(ll_m, 4).tolist()})")
CU = np.cumsum(P_oof[:, :10], 1)
act = np.array([[np.mean(Y < m)] for m in range(1, 11)]).ravel()
print("R@m val actual   :", np.round(act, 4).tolist())
print("R@m val predicted:", np.round(CU.mean(0), 4).tolist())
for m in (1, 3, 5, 10):
    qb = np.quantile(CU[:, m - 1], [0.2, 0.4, 0.6, 0.8]); b = np.searchsorted(qb, CU[:, m - 1])
    print(f"  U(m={m:2d}) by predicted quintile  pred/actual: " +
          "  ".join(f"{CU[b == i, m - 1].mean():.3f}/{np.mean(Y[b == i] < m):.3f}" for i in range(5)))
for m in (1, 5, 10):
    hit = (Y < m).astype(float)
    print(f"  Brier hit@{m}: model {np.mean((CU[:, m - 1] - hit) ** 2):.4f} vs constant {np.mean((act[m - 1] - hit) ** 2):.4f}")
TH = fit(H, D, Y)
T, w, a = unpack(TH, H.shape[1])
print(f"full fit: T {T:.3f}, out-logit coef {np.round(a, 3).tolist()}, rank bias w[:10] {np.round(w[:10], 2).tolist()}")

dd = pickle.load(open(SCR / args.dump, "rb")); Q = dd["q"]; rs = dd["rs"]; ru = dd["ru"]; qids = dd["qids"]
print(f"dump: {len(qids)} queries, rs {np.round(rs[1:], 3).tolist()}")
has = [q for q in qids if Q[q]["ku"] is not None]
KT = np.array([pad(Q[q]["ku"][Q[q]["ku_o"]]) for q in has])
Ht, Dt = feats(KT); Pt = np.exp(logp(TH, Ht, Dt))
UQ = {q: np.r_[0.0, np.cumsum(p[:10])] for q, p in zip(has, Pt)}
_u = pickle.load(open(OUT_DIR / f"{args.unseen_ce}_test_unseen_ce.pkl", "rb"))
_k0 = {q: zs(b[c >= 0]) + args.beta * zs(e[c >= 0]) for q, c, b, e in zip(_u["query_ids"], _u["cand"], _u["base"], _u["ce"])}
_K0 = np.array([pad(np.sort(_k0[q])[::-1]) for q in has]); _P0 = np.exp(logp(TH, *feats(_K0)))
print(f"diagnostic: mean predicted U(10) on test keys WITHOUT the Sinkhorn term {np.cumsum(_P0[:, :10], 1)[:, 9].mean():.4f}, U(1) {_P0[:, 0].mean():.4f}")
print(f"test queries with CE unseen list {len(has)}/{len(qids)}; mean predicted U(10) {np.mean([u[10] for u in UQ.values()]):.4f} (val {CU[:, 9].mean():.4f})")

tgt = rs[1:] / rs[10]


def scurve(sk, t):
    if len(sk) == 0:
        return np.zeros(10)
    p = np.exp(t * (sk - sk.max())); p /= p.sum(); c = np.cumsum(p)[:10]
    return np.r_[c, np.full(10 - len(c), c[-1])] if len(c) < 10 else c


best = None
for t in np.arange(0.1, 5.01, 0.05):
    m_ = np.mean([scurve(Q[q]["skey"], t) for q in qids if len(Q[q]["skey"])], 0)
    err = np.sum((m_ - tgt) ** 2)
    if best is None or err < best[0]:
        best = (err, t, m_)
TS = best[1]
print(f"seen temperature (label-free shape match) {TS:.2f}: mean curve {np.round(best[2], 3).tolist()} vs rs/rs10 {np.round(tgt, 3).tolist()}")
SQ = {q: np.r_[0.0, rs[10] * scurve(Q[q]["skey"], TS)] for q in qids}


def alloc(scurve_of, ucurve_of):
    ks, er = [], 0.0
    for q in qids:
        pq = Q[q]["pq"]; S = scurve_of(q); U = ucurve_of(q)
        v = [pq * S[k] + (1 - pq) * U[10 - k] for k in range(11)]
        ks.append(int(np.argmax(v)))
    return np.array(ks)


def expected(ks, scurve_of, ucurve_of):
    return np.mean([Q[q]["pq"] * scurve_of(q)[k] + (1 - Q[q]["pq"]) * ucurve_of(q)[10 - k] for q, k in zip(qids, ks)])


Sg = lambda q: rs
Ug = lambda q: ru
Uq = lambda q: UQ.get(q, ru)
Sq = lambda q: args.seen_mix * SQ[q] + (1 - args.seen_mix) * rs if len(Q[q]["skey"]) else rs
ks0 = np.array([Q[q]["ks"] for q in qids])
assert (ks0 == alloc(Sg, Ug)).all(), "global rule does not reproduce the dump ks"
Uh = lambda q: 0.5 * UQ.get(q, ru) + 0.5 * ru
cands = {"ac1": (Sg, Uq), "ac2": (Sq, Uq), "ac3": (Sg, Uh)}


PQ = np.array([Q[q]["pq"] for q in qids]); CUo = np.c_[np.zeros(len(Y)), CU]
for nm, mix in (("ac1", 1.0), ("ac3", 0.5)):
    gains = []
    for rep in range(20):
        pqs = np.random.default_rng(rep).choice(PQ, len(Y))
        res = {}
        for rule in ("global", nm):
            tot = 0.0
            for i in range(len(Y)):
                U = ru if rule == "global" else mix * CUo[i] + (1 - mix) * ru
                k = int(np.argmax([pqs[i] * rs[k_] + (1 - pqs[i]) * U[10 - k_] for k_ in range(11)]))
                tot += pqs[i] * rs[k] + (1 - pqs[i]) * (Y[i] < 10 - k)
            res[rule] = tot / len(Y)
        gains.append(res[nm] - res["global"])
    print(f"val semi-synthetic {nm} vs global rule: realised gain {np.mean(gains):+.4f} (sd over pq draws {np.std(gains):.4f}; seen part assumed = rs)")


def rows_for(ks):
    rows = []
    for q, k in zip(qids, ks):
        s_list, u_list = Q[q]["s_list"], Q[q]["u_list"]
        pick = s_list[:k] + u_list[:10 - k]
        for x in s_list[k:] + u_list[10 - k:]:
            if len(pick) >= 10:
                break
            pick.append(x)
        rows.append(list(cat_ids[pick[:10]]))
    return rows


p0 = SCR / f"sub_{args.out}0_global.csv"; write_submission(p0, qids, rows_for(ks0), cat_ids)
import csv
FINP = OUT_DIR / "2020170359_final.csv"
fin = {r[0]: set(r[1:]) for r in list(csv.reader(open(FINP)))[1:]} if FINP.exists() else {}
print("ks distribution current:", np.bincount(ks0, minlength=11).tolist())
for name, (Sf, Uf) in cands.items():
    ks = alloc(Sf, Uf)
    p = SCR / f"sub_{args.out}_{name}.csv"; rows = rows_for(ks); write_submission(p, qids, rows, cat_ids)
    nch = sum(q in fin and set(r) != fin[q] for q, r in zip(qids, rows))
    print(f"{name}: ks distribution {np.bincount(ks, minlength=11).tolist()}, mean {ks.mean():.2f} (current {ks0.mean():.2f}); "
          f"ks changed {np.mean(ks != ks0):.3f}, top-10 set changed rows {nch}; ks shift +1:{np.sum(ks > ks0)} -1:{np.sum(ks < ks0)}")
    print(f"   MODEL ESTIMATE of mean recall under {name}'s own curves: new {expected(ks, Sf, Uf):.4f} vs current ks {expected(ks0, Sf, Uf):.4f} "
          f"(gain {expected(ks, Sf, Uf) - expected(ks0, Sf, Uf):+.4f}); under global curves: new {expected(ks, Sg, Ug):.4f} vs current {expected(ks0, Sg, Ug):.4f}")
    print(f"   -> {p}")
