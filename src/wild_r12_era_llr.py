import argparse, os, pickle, sys
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from common import OUT_DIR, load_all, split_train, item_text

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="cel2kE")
ap.add_argument("--w_scale", type=float, default=1.0)
a = ap.parse_args()
RD = OUT_DIR / "wild" / "r12" / "era_llr"; RD.mkdir(parents=True, exist_ok=True)

catalog, train, test = load_all()
ids = [it["item_id"] for it in catalog]; id2 = {c: i for i, c in enumerate(ids)}
tr, va = split_train(train)
yr = lambda t: t / 1000 / 86400 / 365.25 + 1970


def qfe(q):
    ts = np.sort(yr(np.array([r["timestamp"] for r in q["reviews"]], float)))
    return [ts[0], ts[2], ts[4]]


cache = RD / "X_tfidf.pkl"
if cache.exists():
    X = pickle.load(open(cache, "rb"))
else:
    docs = [item_text(it, max_desc=1000) for it in catalog]
    X = hstack([TfidfVectorizer(min_df=3, max_features=300000, ngram_range=(1, 2), sublinear_tf=True).fit_transform(docs),
                TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=5, max_features=300000, sublinear_tf=True).fit_transform(docs)]).tocsr()
    pickle.dump(X, open(cache, "wb"), protocol=4)
print("X", X.shape, flush=True)


def fit(qs, name):
    f = RD / f"ridge_{name}.npz"
    if f.exists():
        z = np.load(f); return z["P"], z["Ci"]
    idx = np.array([id2[q["item_id"]] for q in qs]); Y = np.array([qfe(q) for q in qs]); P = np.zeros((len(ids), 3)); O = np.zeros_like(Y)
    for j in range(3):
        P[:, j] = Ridge(alpha=3.0).fit(X[idx], Y[:, j]).predict(X)
        for tr_, te_ in KFold(5, shuffle=True, random_state=0).split(idx):
            O[te_, j] = Ridge(alpha=3.0).fit(X[idx[tr_]], Y[tr_, j]).predict(X[idx[te_]])
    R = Y - O; Ci = np.linalg.inv(np.cov(R.T)); np.savez(f, P=P, Ci=Ci)
    print(f"ridge {name}: n {len(idx)} OOF resid sd {R.std(0).round(3)} target sd {Y.std(0).round(3)}", flush=True)
    return P, Ci


def llr(P, Ci, Q, cand):
    v = cand >= 0; cs = np.where(v, cand, 0); d = Q[:, None, :] - P[cs]
    L = -0.5 * np.einsum("nki,ij,nkj->nk", d, Ci, d); L = np.where(v, L, -1e9)
    return np.where(v, L - L.max(1, keepdims=True), -1e9)


def zrow(x, v):
    out = np.zeros_like(x, dtype=float)
    for i in range(len(x)):
        y = x[i][v[i]]; out[i][v[i]] = (y - y.mean()) / (y.std() + 1e-9)
    return out


rv = pickle.load(open(OUT_DIR / "cel2kf_val_unseen_ce.pkl", "rb"))
qm = {q["query_id"]: q for q in va}
cand = rv["cand"]; v = cand >= 0
g = np.array([id2[qm[q]["item_id"]] for q in rv["query_ids"]]); hit = cand == g[:, None]
Qv = np.array([qfe(qm[q]) for q in rv["query_ids"]])
zb, zc = zrow(rv["base"], v), zrow(rv["ce"], v); key0 = np.where(v, zb + zc, -1e9)


def nll(p, idx, L):
    s = np.where(v[idx], p[0] * key0[idx] + p[1] * L[idx], -1e9); s = s - s.max(1, keepdims=True)
    lp = s - np.log(np.exp(s).sum(1, keepdims=True)); hh = hit[idx]
    return -(lp[hh].sum()) / hh.any(1).sum()


def crossfit(L, seed):
    fold = np.random.RandomState(seed).randint(0, 5, len(g)); key1 = key0.copy(); ws = []
    for f in range(5):
        tr_ = np.where(fold != f)[0]; te_ = np.where(fold == f)[0]
        p = minimize(nll, [1.0, 0.3], args=(tr_, L), method="Nelder-Mead").x; ws.append(p[1] / p[0])
        key1[te_] = np.where(v[te_], key0[te_] + (p[1] / p[0]) * L[te_], -1e9)
    return key1, ws


def rk(key, k):
    return np.take_along_axis(hit, np.argsort(-key, 1, kind="stable"), 1)[:, :k].any(1).mean()


def write_probe(tag, key1):
    cep = np.where(v, key1 - zb, -1e4).astype(np.float32)
    pickle.dump({"query_ids": rv["query_ids"], "cand": cand, "base": rv["base"], "ce": cep}, open(OUT_DIR / f"{tag}_val_unseen_ce.pkl", "wb"))


log = open(RD / "build_stats.txt", "a")
def out(s):
    print(s, flush=True); log.write(s + "\n"); log.flush()


Ptr, Citr = fit(tr, "tr"); Pal, Cial = fit(train, "all")
Ltr = llr(Ptr, Citr, Qv, cand)
key1, ws = crossfit(Ltr, 0)
p = minimize(nll, [1.0, 0.3], args=(np.arange(len(g)), Ltr), method="Nelder-Mead").x; wf = p[1] / p[0] * a.w_scale
if a.w_scale == 0:
    key1 = key0.copy()
elif a.w_scale != 1.0:
    sys.exit("only w_scale 0 or 1")
out(f"build {a.tag}: val cross-fit w/temp {np.round(ws,3).tolist()} full-val w/temp {wf:.4f} (scale {a.w_scale}) val R@1/5/10 {rk(key1,1):.4f}/{rk(key1,5):.4f}/{rk(key1,10):.4f}")
write_probe(a.tag, key1)
pt = pickle.load(open(OUT_DIR / "cel2kf_test_unseen_ce.pkl", "rb")); tq = {q["query_id"]: q for q in test}
ct = pt["cand"]; vt = ct >= 0; Qt = np.array([qfe(tq[q]) for q in pt["query_ids"]])
Lt = llr(Pal, Cial, Qt, ct); zct = zrow(pt["ce"], vt)
cet = np.where(vt, zct + (wf * Lt if a.w_scale else 0.0), -1e4).astype(np.float32)
o = dict(pt); o["ce"] = cet; pickle.dump(o, open(OUT_DIR / f"{a.tag}_test_unseen_ce.pkl", "wb"))
out(f"build {a.tag}: test rows {len(ct)} written; top1 changed vs cel2kf {(np.where(vt,cet,-1e9).argmax(1) != np.where(vt,pt['ce'],-1e9).argmax(1)).mean():.4f}")
