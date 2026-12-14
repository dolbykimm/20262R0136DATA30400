import argparse
import pickle

import numpy as np
import scipy.sparse as sp

from common import OUT_DIR, load_all, recall_at_k, write_submission

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="modernbert_v2")
ap.add_argument("--depth", type=int, default=200)
ap.add_argument("--K", type=int, default=10)
ap.add_argument("--lams", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0])
ap.add_argument("--temps", type=float, nargs="+", default=[0.01, 0.02, 0.05])
ap.add_argument("--iters", type=int, default=10)
ap.add_argument("--write", nargs="*", default=None, help="configs to write test subs for, e.g. csls:0.5 sink:0.02")
ap.add_argument("--save_lam", type=float, default=None, help="save CSLS-corrected val/test pickles as <run>c_*")
ap.add_argument("--skip_eval", action="store_true")
args = ap.parse_args()

catalog, train, _ = load_all()
cat_ids = np.array([it["item_id"] for it in catalog])
gold = {q["query_id"]: q["item_id"] for q in train}
N = len(cat_ids)
ld = lambda split: pickle.load(open(OUT_DIR / f"{args.run}_{split}_full.pkl", "rb"))
rv, rt = ld("val"), ld("test")
D = args.depth
cv, scv = rv["cand"][:, :D], rv["score"][:, :D].astype(np.float32)
ct, sct = rt["cand"][:, :D], rt["score"][:, :D].astype(np.float32)
g = [gold[q] for q in rv["query_ids"]]


def to_sparse(cand, s):
    Q = cand.shape[0]
    return sp.csr_matrix((s.ravel(), (np.repeat(np.arange(Q), cand.shape[1]), cand.ravel())), shape=(Q, N))


def topk_col_mean(M, K):
    M = M.tocsc()
    r = np.zeros(N, np.float32)
    for j in range(N):
        v = M.data[M.indptr[j]:M.indptr[j + 1]]
        if len(v):
            r[j] = np.sort(v)[-K:].mean()
    r[r == 0] = r[r > 0].min() if (r > 0).any() else 0
    return r


def rerank(cand, new):
    o = np.argsort(-new, axis=1, kind="stable")
    return np.take_along_axis(cand, o, 1)


def csls(cand_all, s_all, lam, K):
    r = topk_col_mean(to_sparse(cand_all, s_all), K)
    return s_all - lam * r[cand_all]


def sink(cand_all, s_all, T, iters):
    P = np.exp((s_all - s_all.max(1, keepdims=True)) / T)
    P /= P.sum(1, keepdims=True)
    for _ in range(iters):
        col = np.bincount(cand_all.ravel(), weights=P.ravel(), minlength=N)
        P = P / np.maximum(1.0, col)[cand_all]
        P /= P.sum(1, keepdims=True)
    return P


def r10(order):
    return recall_at_k([list(cat_ids[c]) for c in order], g)


print(f"base val R@10 {r10(cv):.4f}   (depth {D})")
Qv = len(cv)
both_c, both_s = np.concatenate([cv, ct]), np.concatenate([scv, sct])
res = {}
if args.skip_eval:
    args.lams, args.temps = [], []
for lam in args.lams:
    a = r10(rerank(cv, csls(cv, scv, lam, args.K)))
    b = r10(rerank(cv, csls(both_c, both_s, lam, args.K)[:Qv]))
    res[f"csls:{lam}"] = (a, b)
    print(f"csls lam={lam:<5} K={args.K}: val-only {a:.4f}  val+test {b:.4f}")
for T in args.temps:
    a = r10(rerank(cv, sink(cv, scv, T, args.iters)))
    b = r10(rerank(cv, sink(both_c, both_s, T, args.iters)[:Qv]))
    res[f"sink:{T}"] = (a, b)
    print(f"sink T={T:<5} iters={args.iters}: val-only {a:.4f}  val+test {b:.4f}")

if args.save_lam is not None:
    new_all = csls(both_c, both_s, args.save_lam, args.K)
    for split, sl, qids in (("val", slice(0, Qv), rv["query_ids"]), ("test", slice(Qv, None), rt["query_ids"])):
        c, s = both_c[sl], new_all[sl]
        o = np.argsort(-s, axis=1, kind="stable")
        out = OUT_DIR / f"{args.run}c_{split}_full.pkl"
        pickle.dump({"query_ids": qids, "cand": np.take_along_axis(c, o, 1), "score": np.take_along_axis(s, o, 1)}, open(out, "wb"))
        print("saved", out)

for cfg in args.write or []:
    kind, v = cfg.split(":")
    v = float(v)
    new = csls(ct, sct, v, args.K) if kind == "csls" else sink(ct, sct, v, args.iters)
    order = rerank(ct, new)
    t1 = len(set(order[:, 0].tolist()))
    print(f"write {cfg}: distinct top-1 on test {t1}/{len(order)}")
    write_submission(OUT_DIR / f"sub_{args.run}_{kind}{v}.csv", rt["query_ids"], [list(cat_ids[c[:10]]) for c in order], cat_ids)
print("base distinct top-1 on test", len(set(ct[:, 0].tolist())))
